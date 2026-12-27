# Study 4: do stored-copy encoders beat no encoding on ibm_kingston?

**Question.** Study 2 found that encoding the stored copy (dual-rail, a 1.5-qubit code, one-hot) beats no encoding by a
wide margin under pure T1 decay with free gates. The Kingston runs on 2026-12-13 then showed what limits storage on a
real chip: coherent phase drifts of a few kHz on every stored qubit, free-decay T2\* instead of echo T2, and about twice
the per-pair loss that the calibration predicts. Does any encoder still beat no encoding once all of that is in the
model, and does one deserve QPU time in January?

## Short answer

**No encoder deserves hardware time in January.** No QPU time was used for this study.

1. **With the phase correction we can actually do (virtual Z from a calibration taken 20 to 40 minutes earlier), every
   encoder is worse than no encoding at every storage time where the learner still beats single-copy learners**
   (up to about 50 us). At 50 us the per-qubit rate is 0.13 to 0.32 lower with an encoder, which means 1.4x to 2.4x more
   copies at n = 4. The reason is that an encoded logical phase is the *difference* of two physical drifts, so
   the leftover drift after correction is about 1.4x larger, and dephasing hits both qubits. The one exception is the
   2-qubit code found by retraining (below): it spreads one excitation over two qubits, which averages their drifts.
   With calibrated errors it ties or slightly wins (+0.05 per qubit at 37 us, +0.01 at 50 us, within the draw noise),
   but with the 2.3x errors we actually measure it loses by 0.10 to 0.24.
2. **Even with the phase drift removed perfectly**, only the short 1.5-qubit code (vacuum + one excitation on 3 qubits,
   5 CZ each way) helps, and only a little. It starts to help at 65 us and gains 0.03 per qubit at 100 us (about 9% fewer
   copies at n = 4). It moves the storage limit (rate = -1) from 137 to 150 us. With the 2.3x gate and readout errors we
   measure on the chip, it breaks even only at 126 us, which is where the advantage ends anyway. Dual-rail always loses.
   One-hot breaks even only after the limit.
3. **Perfect decoupling would change this.** If the stored qubits kept their echo T2 with no phase error (an upper
   bound; our XpXm decoupling did not achieve it), one-hot helps from 61 us and pushes the storage limit from 172 to
   220 us, and the 1.5-qubit code helps from 48 us (limit 204 us). With the measured excess errors, the gains shrink to
   a limit of 159 to 172 us.
4. **Training does not rescue it.** Encoders retrained on the Kingston storage channel (T1 plus T2\*, free gates) gain
   at most 0.01 to 0.04 per qubit over the hand-built codes. As circuits, they need 6, 58 and 312 CZ in total and all
   lose to no encoding. Study 2's trained 1.5-qubit encoder needs 58 CZ and loses everywhere.
5. **A simple rule explains most of this** (proved in `docs/theorem_section.tex`, Corollary 4). With perfect gates,
   dual-rail beats no encoding only if T2 > 4/3 T1, and one-hot only if T2 > 16/25 T1. Our 8 measured stored qubits have
   T2\*/T1 = 0.48 to 1.39 (median 1.0), so dual-rail cannot win before gates are even counted, and one-hot wins only
   slightly. With echo T2 (T2/T1 = 1.07 to 1.71) both rules are easier to meet, which is why the decoupling bound looks
   better.

**Recommendation.** Spend January's QPU time on the stored qubits' phase and dephasing (staggered decoupling, or
tracking the drift right before the run), not on encoders. If a decoupling sequence delivers close to echo T2 on the
stored qubits, a one-hot or 1.5-qubit run at 100 to 200 us becomes worth one short job. Until then, the model says it
would only add gate errors.

![gain over no encoding](../results/kingston_encoders/gain_vs_tmem.png)

![rates](../results/kingston_encoders/rates_vs_tmem.png)

Grey areas mark storage times past the single-copy limit of the unencoded learner, where gains no longer matter.

## Model

Code: `src/qmem/kingston_encoders.py`, run: `experiments/kingston_encoders.py`, figures and tables:
`experiments/analyze_kingston_encoders.py`.

- **Stored block.** k logical + m ancilla qubits on a line: preparation noise on the data qubits, the compiled noisy
  encoder, idle for t_mem (each physical qubit with its own T1, T2\* and detuning), the compiled noisy decoder, then
  ancilla readout with confusion errors. The flag goes to the learner. Gates use the qmem.hardware noise convention
  (relaxation for the gate time, then depolarizing up to the reported error). The fresh copy and the Bell measurement
  are the same as for the unencoded learner. Hand circuits are compiled over every placement of the roles on the line;
  the decoder is the exact inverse circuit, so routing cancels.
- **Speed.** The gate stages are recorded once as superoperators (`SuperDM` runs `qmem.hardware.run_noisy` unchanged
  but composes the channel instead of applying it); only the cheap idle part changes per qubit draw.
- **Checks** (`tests/test_kingston_encoders.py`, 12 tests): exact agreement with study 2's tables for perfect gates and
  pure T1 (error < 1e-14), with study 3's unencoded and one-hot Kingston models, with the closed forms of the theorem
  section, and with the coherent-phase penalty log2|cos phi|.
- **Qubits.** A pool of the 8 stored-qubit calibrations measured on Kingston on 2026-12-13 (two Ramsey calibrations,
  qubits 149, 14, 95, 21 and 21, 28, 33, 95): T1, free-decay T2\*, echo T2, detuning. Each physical qubit of a block is
  drawn from the pool (distinct qubits), and the rate is averaged over all or 300 to 400 draws. These are the best qubits
  we found by screening, so the pool flatters encoders, which need 2 to 4 good neighbouring qubits per block.
- **Gate and readout errors.** Means over the 8 couplers used in those runs: SX 2.6e-4, CZ 2.5e-3, readout
  P(1|0) 0.44%, P(0|1) 0.97%. "2.3x errors": gate and readout errors scaled by 2.32 so that the unencoded rate at
  t_mem = 0 matches the -0.13 measured in the Kingston scaling run.
- **Phase scenarios.** *Uncorrected*: each qubit keeps its measured detuning. *Corrected*: residual detuning drawn from
  N(0, 2.6 kHz), the rms change of the drifts of q21 and q95 between the two calibrations 40 minutes apart.
  *Ideal*: no residual. *Echo bound*: echo T2 and no detuning, with no decoupling pulse errors.
- **Figure of merit.** The per-qubit information rate r of studies 2 and 3. Copies grow like 2^(-r n), the learner beats
  single-copy learners while r > -1, and a rate gain d means 2^(-4d) times the copies at n = 4. The model's unencoded
  storage limits (r = -1) match the hardware: uncorrected 27 to 29 us (measured crossing below 25 us), corrected 48 to
  50 us (measured 50 to 75 us at n = 4), screened and freshly recalibrated qubits 126 to 137 us (measured 129 us).

## Results

Gain in per-qubit rate over no encoding (positive = encoder helps), and the storage limit. `summary.csv` has all
scenarios and encoders.

| errors | phase | encoder | CZ total | gain 50 us | gain 100 us | starts to help | limit (r = -1) |
|---|---|---|---|---|---|---|---|
| calibrated | corrected | none | 0 | 0 | 0 | | 48 us |
| | | dual-rail | 2 | -0.32 | -0.15 | never before the limit | 35 us |
| | | 1.5-qubit code | 10 | -0.13 | -0.19 | never before the limit | 45 us |
| | | one-hot | 24 | -0.26 | -0.40 | never before the limit | 41 us |
| | | retrained 1+1 | 6 | +0.01 | -0.52 | 27 us (ties until ~50 us) | 49 us |
| 2.3x | corrected | none | 0 | 0 | 0 | | 50 us |
| | | best encoder (1.5-qubit code) | 10 | -0.29 | -0.42 | never before the limit | 42 us |
| | | retrained 1+1 | 6 | -0.24 | -0.72 | never | 43 us |
| calibrated | ideal | none | 0 | 0 | 0 | | 137 us |
| | | dual-rail | 2 | -0.10 | -0.18 | never | 110 us |
| | | 1.5-qubit code | 10 | -0.01 | +0.03 | 65 us | 150 us |
| | | one-hot | 24 | -0.07 | -0.03 | 141 us | 137 us |
| 2.3x | ideal | none | 0 | 0 | 0 | | 126 us |
| | | 1.5-qubit code | 10 | -0.07 | -0.03 | 126 us | 126 us |
| | | one-hot | 24 | -0.20 | -0.17 | never | 102 us |
| calibrated | echo bound | none | 0 | 0 | 0 | | 172 us |
| | | 1.5-qubit code | 10 | 0.00 | +0.05 | 48 us | 204 us |
| | | one-hot | 24 | -0.02 | +0.06 | 61 us | 220 us |
| 2.3x | echo bound | none | 0 | 0 | 0 | | 159 us |
| | | 1.5-qubit code | 10 | -0.06 | -0.01 | 105 us | 172 us |
| | | one-hot | 24 | -0.15 | -0.07 | 149 us | 162 us |

Without any phase correction every encoder is worse than none before the (very short, 17 to 29 us) limit. Past the
limit the curves jump around, because fixed detunings make the X/Y signal oscillate.

**Retrained encoders** (`experiments/kingston_retrain.py`, `retrain.csv`). Storage step alone, perfect gates, pool mean
T1 = 331 us and T2\* = 338 us:

| storage | none | dual-rail | retrained 1+1 | 1.5-qubit code | retrained 2+1 | one-hot | retrained 2+2 |
|---|---|---|---|---|---|---|---|
| 50 us | -0.322 | -0.372 | -0.301 | -0.278 | -0.276 | -0.259 | -0.256 |
| 100 us | -0.645 | -0.744 | -0.608 | -0.550 | -0.543 | -0.517 | -0.508 |
| 150 us | -0.967 | -1.116 | -0.919 | -0.816 | -0.802 | -0.776 | -0.752 |

Training finds almost nothing beyond the hand codes. For one physical ancilla it replaces dual-rail by a code that shares a
single excitation across both qubits (logical states differ in the sign of the vacuum part); that beats no encoding by
0.02 to 0.05 with free gates. With its 6 CZ counted it loses whenever the phase drift is fully corrected or absent, and
it ties no encoding with the realistic drift and calibrated errors (because the shared excitation averages the two
qubits' drifts); with the measured 2.3x errors it loses in every scenario. The retrained 2+1 and 2+2 encoders are general unitaries
and compile to 58 and 312 CZ; they lose by 0.3 and 1.5 per qubit (0.7 and 3.6 with the 2.3x errors).

## Caveats

- The qubit pool is the 8 best stored qubits we measured. Real blocks need neighbours, often worse ones, so this favours
  encoders.
- The drift model is a fixed residual detuning per qubit and run. Slow drift within a run, TLS beating (seen on q149),
  leakage and readout crosstalk are not modelled beyond the 2.3x error scaling.
- The echo bound ignores the errors of the decoupling pulses themselves, which on Kingston made Z-type storage worse.
- The ideal-phase results with the 1.5-qubit code depend on calibrating each of its 3 physical qubits right before the
  run; that costs about 10 s of QPU per calibration.

## Reproduce

```
pip install qiskit qiskit-aer "qiskit-ibm-runtime==0.52.1" jax numpy scipy pandas matplotlib pytest
export OMP_NUM_THREADS=1            # small matrices: BLAS threads only slow this down
python experiments/kingston_retrain.py --restarts 4                                   # ~25 min
python experiments/kingston_encoders.py --noise calibrated --tag cal                  # parts can run in parallel
python experiments/kingston_encoders.py --noise excess --tag exc
python experiments/analyze_kingston_encoders.py
python -m pytest tests/test_kingston_encoders.py
```
