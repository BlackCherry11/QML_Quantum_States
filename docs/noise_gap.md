# Why the hardware loses signal about 2x faster than the calibrated model

Data: the runs on `ibm_kingston` and `ibm_fez` from 2026-12-13 (`results/ibm_run/`). No new QPU time was used.
Code: `src/qmem/noise_gap.py`, `experiments/noise_gap.py`. Output: `results/noise_gap/` (`summary.md` lists every
number with its 95% bootstrap interval over tasks).

## Short answer

The extra loss is **not** crosstalk between pairs, readout crosstalk, drift or leakage. On both chips it behaves like an
**extra isotropic (depolarizing-type) error of about 3% per pair on Kingston and 4% on Fez.** Its fingerprint fits two
causes equally well:

- a two-qubit gate error about 13x the reported CZ error, or
- qubits starting in |1> about 0.8% (Kingston) and 1.0% (Fez) of the time.

The size varies a lot from pair to pair (0 to 13%). Each pair keeps its own level for at least two hours, and the level
has nothing to do with the reported calibration (|correlation| < 0.2). Readout is as reported: the fit puts the extra
readout error at 0.000.

Adding this one extra error to the model reproduces the measured signal from n = 2 to n = 48. A model fitted on Kingston
also predicts Fez to within about 30%. The Fez fit overshoots the loss on Kingston, because Fez's extra error is larger.

## How

In every shot, both copies of a pair are prepared in eigenstates of the same Pauli basis, with known signs. So the
ideal Bell measurement has one deterministic parity: `w` for Z, `u` for X and `u xor w` for Y. Every pair in every shot
is therefore a known-answer test of the whole pair circuit (preparation, CZ, readout). That gives 10^4 to 10^5 shots
per pair and basis in each run. The preparations of the scaling and crosstalk runs were not saved, but they were
regenerated exactly from the seeds (checked against the saved tasks).

From the bits we get, for each pair, the three contrasts `c_X, c_Y, c_Z` and their split into Bell-frame flip classes:

- **u only:** readout of A, or Z errors.
- **w only:** readout of B, or X errors.
- **both bits:** Y errors or correlated two-qubit errors. Independent readout flips can't produce this class.

We also get the error asymmetry, the bias of the free bit, shot-to-shot memory, same-shot correlations between pairs,
how a fixed pair's contrast changes as more pairs run at once, and how it changes over two hours. Each candidate effect
is then added to the calibrated pair model, sized to match the measured mean loss, and its fingerprint is compared with
the data.

## Results (all 48 pairs of each chip's n = 48 run; 95% CI)

| | Kingston | Fez |
|---|---|---|
| pair infidelity, measured / model | 0.060 / 0.031 | 0.080 / 0.041 |
| ratio (the "2x") | 1.96 [1.94, 1.98] | 1.96 [1.94, 1.98] |
| per-qubit rate, measured / model | -0.135 / -0.067 | -0.182 / -0.091 |
| extra error per pair, mean / median | 0.029 / 0.023 | 0.039 / 0.036 |
| extra flips u / w / both | 0.0077 / 0.0064 / 0.0079 | 0.0102 / 0.0077 / 0.0114 |
| isotropic share of the extra (1 = fully isotropic, 0 = readout-like) | 1.07 [1.02, 1.13] | 1.16 [1.11, 1.22] |
| fitted extra readout flips | 0.000 | 0.000 |
| fitted extra isotropic error | 0.032 [0.030, 0.033] | 0.046 [0.044, 0.048] |
| fixed pair's contrast change per doubling of n | -0.0005 [-0.0008, -0.0002] | -0.0011 [-0.0015, -0.0008] |
| correlation of the extra error with the reported readout / CZ error | -0.18 / -0.07 | 0.12 / 0.16 |

Figures: `results/noise_gap/gap_fingerprint.png`, `gap_ruled_out.png`, `gap_closure.png`.

## What each test rules out

| candidate | size needed alone | verdict | why |
|---|---|---|---|
| readout under-reported (x k) | k = 2.2 | **ruled out** | It gives no 'both' flips (the data have as many as the other classes). It also predicts a larger err0/err1 asymmetry and more pattern correlation with the reported readout than the data show. |
| extra symmetric readout flips | 1.1% / 1.5% | **ruled out** | Same reason: no 'both' flips. The two-effect fit gives it 0. |
| simultaneous-readout / operation crosstalk | | **ruled out as the main cause** | A fixed pair barely changes from n = 2 (4 qubits read) to n = 48 (96 qubits): 0.2-0.5% in total, about 10% of the extra loss. Errors on different pairs in the same shot are uncorrelated (joint/product ratio 0.92-1.20, mean about 1.03), and packed vs spread layouts differ by 0.011 [-0.011, 0.033]. |
| correlated / collective errors | | **ruled out** | The measured signal equals the product of each pair's measured contrast at every n (ratio 0.99-1.01). The whole loss is local to pairs. |
| drift | | **ruled out on the 2 h scale** | Each pair re-measured over 2 h (up to 13 times) stays within about 1%. Exception: one TLS episode (q94-q95 at 0.75, recovering to 0.95 within 1 h). IBM's reported calibration stayed the same all day. |
| leakage (reads 1) | 2.3% / 3.1% | **ruled out** | It would bias the free bit and the error asymmetry by about 0.02. Measured: 0.000-0.002. |
| reset failure / memory | | **ruled out** | The error rate doesn't depend on the previous shot's bits (difference < 0.001). Errors cluster weakly for one shot (x1.2-1.5) and not beyond. |
| extra dephasing (Z) or bit flips (X) | 1.2% / 1.6% | **ruled out** | These would put the extra error in only one class. |
| CZ conditional-phase error | 0.60 / 0.70 rad | **ruled out** | It would put the extra error only in 'both'. |
| CZ error under-reported (x k) | k = 13 / 12 | **fits the fingerprint** | It is isotropic. But the size is implausible against IBM's randomized benchmarking, and the extra error does not scale with the reported CZ error. |
| SX error under-reported (x k) | k = 10 | partly | Isotropic share 0.82, slightly below the data. |
| extra isotropic two-qubit error | 3.0% / 4.1% | **fits** | |
| initialisation error (starts in |1>) | 0.76% / 1.03% per qubit | **fits** | The preparation gate then makes the opposite eigenstate in every basis, which is isotropic. A qubit-dependent thermal population would also explain why the extra error varies by pair, is steady for hours and is absent from the gate and readout numbers. |

The existing data cannot tell the last two apart. Both are isotropic, and neither leaves a mark on asymmetry or memory.
The heralded setting of the readout calibration (`experiments/ibm_readout_cal.py`) can: it measures each qubit once
before preparing it. A starting |1> population of ~0.7% would show up directly. If it is much smaller, the extra error
is in the gates.

## Closure

A model with one extra global isotropic error per chip reproduces Kingston's signal from n = 2 to 48 (fitted on
Kingston). It also predicts Fez to within 15-30% (`gap_closure.png`). The Fez fit applied to Kingston loses too much signal (0.055 against 0.105 at n = 48), because the extra error differs between chips. On its own chip, the Fez fit is a little low at
mid n, because the first (best) pairs carry less extra error than the average pair. A single global number cannot
capture the pair-to-pair spread.

## What it means for the project

- The 2x is a property of the pairs, not of running many pairs at once. The learner's advantage still grows with n.
  The per-qubit rate is -0.13 to -0.18, far from -1.
- **Choose pairs by a short in-situ test, not by the calibration.** Among the 48 pairs, the best 24 chosen by measured
  contrast have a rate of -0.095, against -0.113 when chosen by the calibrated model (Kingston). For Fez the figures are
  -0.127 and -0.151. The scaling run is such a test, so its data can rank couplers for the next batch.
- Next on hardware, in the 330 s runbook (`docs/runbook_330s.md`):
  - readout calibration with herald, to separate initialisation from gate error and to confirm readout is as reported;
  - full-size crosstalk test;
  - a repeat of the scaling run, to see whether each pair keeps its level across days.

## Bootstrap error bars on the hardware numbers

`experiments/bootstrap_hardware.py` → `results/ibm_run/bootstrap/`, resampling tasks (1000 resamples). Headline values:

| number | value | 95% CI |
|---|---|---|
| per-pair log-signal loss, meas / model, Kingston | 1.92x | [1.85, 2.00] |
| same, Fez | 1.95x | [1.83, 2.10] |
| 70% crossing with Clifford shadows, screened + corrected storage | 132 us | [113, 144] us |
| 90% crossing, same run | 64 us | [62, 74] us |
| phase-corrected (first qubits) 70% crossing | between 50 and 75 us | (bracketed: 75 us not resolved with 128 copies) |
| uncorrected / DD 70% crossing | below 25 / 25-50 us | (bracketed) |
| Kingston n = 48, copies for 70% | 88 | [64, 115] |
| Kingston n = 32, copies for 70% / 90% | 20 / 124 | [17.5, 23.5] / [106, 148] |
| Fez n = 32, copies for 70% / 90% | 39 / 216 | [31, 50] / [182, 249] |
| crosstalk test: packed minus spread signal ratio | +0.011 | [-0.011, +0.033] |

Every condition (each storage time, each n, both layouts) is listed in `storage_ci.csv`, `scaling_ci.csv`,
`crosstalk_ci.csv`, `crossings_ci.csv` and `scaling_slopes_ci.csv`. The copies needed are re-estimated with fresh
random snapshot subsets, so the central values differ from the earlier tables by a few percent. The crossing times use
log-linear interpolation. Where a storage time was not resolved within the 128 copies taken, the crossing is bracketed
and the table gives the bracket. The decoder re-analysis (`ibm_decoders.py`) is not re-bootstrapped here.

## Update 2026-12-26

The heralded readout calibration rules out initialisation, and readout above the reported value explains about a quarter
of the mean excess, mostly on a few couplers. The excess of each coupler repeats after 13 days (correlation 0.88). See
`docs/kingston_20261226.md`.
