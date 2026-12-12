# Study 3: the two-copy learner under IBM gate, readout and idle errors

**Question.** Studies 1 and 2 put noise only on the stored copy (T1 during storage) and treated the Bell measurement as
perfect. On a real IBM device every step has errors: preparing the copies, the two-qubit gate of the Bell measurement,
single-qubit gates, readout, and relaxation while the circuit runs. How large can n get before the advantage over the
best single-copy learner disappears? How does that change as hardware improves? Does the one-hot encoder from study 2
still help once its own gates are counted? Does readout-error mitigation change anything?

## Short answer

1. **On today's IBM devices, the advantage does not stop at any n we can test.** Readout errors, gate errors and idle
   errors make each qubit pair cost a small, fixed fraction of the signal. For the two-copy learner, the copies needed grow
   like `2^(-r n)`. Here `r` is a per-qubit rate: about `-0.03` on Heron r3 (ibm_boston, ibm_pittsburgh), `-0.06` to
   `-0.07` on Heron r2, and `-0.13` on Eagle r3 (ibm_brisbane). The single-copy learner needs about `2^n` copies. So the
   gap *widens* with n as long as `r > -1`, and today's devices are far from that limit. With the uniform median
   calibration, n = 12 needs about 8 copies for 90% accuracy on Heron r3 and 21 on Eagle, against 16,200 for noiseless
   Clifford shadows.
2. **With each chip's real per-qubit calibration**, we pick the best couplers and go up to n = 48 (96 physical qubits).
   The two-copy learner then needs 22 (Boston, Pittsburgh) to 2,700 (Brisbane) copies for 90% accuracy. The single-copy
   learner needs about 10^15. So the honest answer to "largest n" is: in this noise model, the limit is the size of the
   chip, not the noise. The model has no crosstalk, leakage or drift (see Caveats).
3. **The margin is large.** Every error rate (gate errors, readout errors, 1/T1, 1/T2) would have to grow by **26x
   (Heron r3), 13 to 15x (Heron r2) or 7x (Eagle)** before the advantage stops growing with n. At that point, for
   example, readout error would be about 11 to 13% and two-qubit gate error 2 to 6%.
4. **Readout error uses most of the budget**: about two thirds to three quarters of the rate loss. Two-qubit gate errors are next. Idle T1/T2
   during the short (about 0.2 us on Heron) Bell circuit hardly matters.
5. **Storage time is what actually limits a memory experiment.** If the stored copy has to wait, the advantage at large
   n survives a storage time of up to **139 us (Pittsburgh), 148 us (Boston), 74 us (Kingston), 44 us (Fez) and 69 us
   (Brisbane)**. With real T2 < 2 T1, this is shorter than the pure-T1 estimate from study 1, about 0.7 T1.
6. **The one-hot encoder does not pay for itself at realistic storage times.** Compiled to native gates, it costs 12
   two-qubit gates each way on a line of 4 qubits. On Heron r3 it starts to help only after a 33 to 49 us wait, and it
   extends the storage limit by only 16 to 27% (139 to 161 us on Pittsburgh, 148 to 188 us on Boston). The main reason
   is dephasing (T2), which the one-hot code does not protect against. On Heron r2 and Eagle it always hurts. At n = 4 on
   Heron r3 it saves at most 1.3 to 1.4x copies (at 150 to 200 us of storage), and nothing below 100 us. Study 2's large gains depend on pure amplitude damping and free
   gates. With T2 = 2 T1 the encoder still helps a lot (dotted lines in the memory figure), so the result is about real
   T2, not about the code.
7. **Readout-error mitigation changes nothing.** Neither readout twirling nor twirling with rescaling (TREX) changes the
   copies needed, at today's errors or at 8x and 16x worse errors. Rescaling multiplies each query's estimate by a constant
   and cannot add information. Twirling removes the bias from asymmetric readout, but that bias never cost accuracy.

## Setting and noise model

Same task as before: `rho = (I + a P)/2^n` with an unknown Pauli `P`, `a = ±0.95`. The learner is told two candidate
Paulis and must say which one is `P`. "Copies" counts copies of `rho` (2 per Bell snapshot).

**Circuit.** A physical design that suits IBM hardware:

- **Preparation with single-qubit gates only.** `rho` is a mixture of product states. On the support of `P`, put
  qubit `k` in the eigenstate of `P_k` with sign `s_k`, with the signs uniformly random under the constraint
  `prod s_k = sign`, where `sign = +1` with probability `(1+a)/2`. Off the support, use a random Z-basis state. The
  average over signs is exactly `rho` (checked in `tests/test_hardware.py`). Each copy is a fresh random product state
  every shot, drawn independently for copies A and B. We charge two SX pulses of error and duration per prepared qubit.
- **Bell measurement** of each pair `(A_i, B_i)`: CX(A→B), H(A), Z readout of both. Qiskit compiles this to native
  gates: on Heron `1 CZ + 3 SX` (about 0.2 us including preparation), on Eagle `1 ECR + 2 SX` (about 0.9 us). The pairs
  run in parallel and need only the couplers `A_i – B_i`, with no other connectivity, because preparation uses
  single-qubit gates. The depth is the same for every n.
- **Storage (optional):** copy B idles for `t_mem` before the Bell measurement.

**Noise.** We use the same convention as qiskit-aer's device models. After each gate, the qubits it acts on undergo
thermal relaxation (T1, T2) for the gate duration. Then depolarizing noise brings the gate's average infidelity up to the
calibrated error per gate. A qubit waiting for its partner relaxes. RZ is virtual (no error, no time). Readout uses
asymmetric flips `p(1|0)`, `p(0|1)`. Crosstalk, leakage, drift and non-Markovian noise are not modelled.

**Exact reduction (`src/qmem/hardware.py`).** All noise acts locally on pairs. So the noisy circuit equals an ideal Bell
measurement preceded by a 2-qubit channel `Lambda` on each pair, built as `U_ideal† ∘ Readout ∘ NoisyCircuit ∘ PrepNoise`
and stored as a 16 x 16 Pauli transfer matrix. Then

    E[v_Q] = sum over alpha, beta in {I, P} of tr(alpha rho) tr(beta rho) prod_i Lambda[Q_i Q_i, alpha_i beta_i],

which is exact, including the non-unital parts (T1, asymmetric readout); no Pauli twirl is used. The learner's data
`(v_P, v_R)` per snapshot is then a 4-outcome multinomial, as in studies 1 and 2. The encoded case uses the same reduction
with flagged block channels.

**Validation.** `tests/test_hardware.py` builds the full 2n-qubit circuit in **qiskit-aer** (density-matrix method,
with Aer's own thermal-relaxation and depolarizing channels) and an independent ASAP schedule. It covers n = 2 and 3,
Heron and Eagle gate sets, with and without storage, and errors amplified 5x so that any mismatch would show. It also
covers the one-hot encoded block (6 qubits, n = 2, flags included). `E[v_P]`, `E[v_R]`, `E[v_P v_R]` and the
per-flag probabilities agree to 1e-6. A deliberately wrong model, with p(0|1) and p(1|0) swapped, gives visibly
different values.

**Calibration data.** We use median figures from the calibration snapshots shipped with `qiskit-ibm-runtime` 0.52.1
(`FakeBoston`, `FakePittsburgh`, `FakeKingston`, `FakeFez`, `FakeBrisbane`, among others). These are copies of the
devices' published calibrations, with the snapshot dates below. `experiments/extract_calibrations.py` regenerates
`results/hardware/calibrations.csv`. Live figures appear on the IBM Quantum Platform compute-resources page; see
[IBM docs, "QPU information"](https://quantum.cloud.ibm.com/docs/en/guides/qpu-information) for how they are defined.

| device | family | snapshot | 2q gate | 2q error | SX error | p(1\|0) | p(0\|1) | T1 | T2 |
|---|---|---|---|---|---|---|---|---|---|
| ibm_boston | Heron r3 | 2026-04-17 | CZ 68 ns | 1.27e-3 | 1.4e-4 | 0.39% | 0.49% | 292 us | 353 us |
| ibm_pittsburgh | Heron r3 | 2026-04-17 | CZ 88 ns | 1.54e-3 | 2.0e-4 | 0.27% | 0.59% | 299 us | 317 us |
| ibm_kingston | Heron r2 | 2026-04-15 | CZ 68 ns | 1.80e-3 | 2.3e-4 | 0.88% | 1.15% | 283 us | 144 us |
| ibm_fez | Heron r2 | 2025-02-26 | CZ 84 ns | 3.82e-3 | 2.3e-4 | 0.39% | 1.15% | 145 us | 88 us |
| ibm_brisbane | Eagle r3 | 2025-02-26 | ECR 660 ns | 7.68e-3 | 2.4e-4 | 2.05% | 1.32% | 232 us | 150 us |

The single-copy baseline is **noiseless** Clifford shadows. That is conservative: on hardware the conventional learner
would also be noisy, and its random Clifford circuits are much deeper. Its cost fits `copies ≈ 1.59·2^n` (70%) and
`4.07·2^n` (90%) at n = 6 to 12.

## Results

### 1. Copies vs n at today's error rates (`copies_vs_n_devices.png`)

Learned decoder, mean of 3 seeds, no storage wait. The minimum possible value is 2 copies (one snapshot).

| n | Clifford (noiseless) 70% / 90% | Boston | Pittsburgh | Kingston | Fez | Brisbane |
|---|---|---|---|---|---|---|
| 4 | 26 / 69 | 2.0 / 6.8 | 2.0 / 6.9 | 2.0 / 7.7 | 2.0 / 7.5 | 2.0 / 9.4 |
| 8 | 416 / 1,035 | 2.0 / 7.6 | 2.0 / 7.7 | 2.1 / 9.8 | 2.1 / 9.6 | 2.8 / 14.2 |
| 12 | 6,383 / 16,204 | 2.1 / 8.7 | 2.2 / 8.2 | 2.5 / 12.6 | 2.5 / 11.8 | 3.9 / 20.9 |

(For comparison, the noiseless two-copy learner from the reproduction needs 2 / about 6.) The hand-written mean
estimator gives the same numbers as the logistic decoder within seed noise.

### 2. Real chips, per-qubit calibrations, up to n = 48 (`real_chips.png`, `chip_pairs.csv`, `copies_needed_chips.csv`)

Each coupler gets its own channel (its own CZ/ECR error, plus the mean of its two qubits' SX error, readout and T1/T2).
We take the best `n` couplers greedily as a matching. The chips offer 51 to 63 usable pairs this way.

| n | Boston | Pittsburgh | Kingston | Fez | Brisbane | Clifford (noiseless, extrapolated) |
|---|---|---|---|---|---|---|
| 16 | 8.4 | 9.0 | 12.0 | 12.1 | 21 | 2.7e5 |
| 32 | 13.5 | 13.5 | 25 | 28 | 109 | 1.7e10 |
| 48 | 22 | 22 | 94 | 83 | 2,703 | 1.1e15 |

(copies for 90% accuracy.) The summed rate `sum_i r_i` over the chosen pairs predicts these numbers well. Bad qubits
matter only once you run out of good ones. For example, Kingston has a few very bad qubits (readout near 50%), which the selection
skips until n ≈ 60.

### 3. How much worse could the hardware be? (`error_scaling.png`, `thresholds.csv`, `rates_vs_scale.csv`)

We scale every error by `lambda`: gate errors, readout flips, 1/T1 and 1/T2. The advantage still grows with n while
`r > -1`:

| device | rate today | lambda* (r = -1) | 2q error at lambda* | readout error at lambda* |
|---|---|---|---|---|
| ibm_boston | -0.033 | 27 | 3.5% | 12% |
| ibm_pittsburgh | -0.035 | 26 | 4.1% | 11% |
| ibm_kingston | -0.071 | 13 | 2.3% | 13% |
| ibm_fez | -0.062 | 15 | 5.6% | 11% |
| ibm_brisbane | -0.125 | 7 | 5.6% | 12% |

All five thresholds sit near 11 to 13% readout error. That is the quantity that matters. The learning sweep confirms the
threshold. At 24x Pittsburgh's errors, the 70% target at n = 12 still needs fewer copies than Clifford (1,805 vs 6,383).
At 32x, the advantage is gone from n ≈ 8.

**Error budget** (`error_budget.png`), as the share of the rate loss when only one source is switched on: readout 65 to
72%, two-qubit gate 10 to 16%, single-qubit gates 4 to 15%, T1/T2 during the circuit 6 to 11% (shares of the
summed single-source losses; Pittsburgh, Boston, Fez, Brisbane).

### 4. Storage time and the one-hot encoder (`memory_and_encoder.png`, `rates_vs_tmem.csv`)

| device | storage limit, no encoding | with compiled one-hot | encoder starts to help after |
|---|---|---|---|
| ibm_boston | 148 us | 188 us | 33 us |
| ibm_pittsburgh | 139 us | 161 us | 49 us |
| ibm_kingston | 74 us | 61 us | never (always worse) |
| ibm_fez | 44 us | 35 us | never in the useful range |
| ibm_brisbane | 69 us | 39 us | never |

The storage limit is the `t_mem` where `r = -1`. The finite-n sweep agrees: at n = 10 on Pittsburgh, the no-encoding
learner crosses the Clifford cost (1,616 copies at 70%) between 150 us (1,793) and 200 us (18,583). The one-hot learner
crosses it between 150 us (813) and 200 us (5,451).

- **Compiled one-hot encoder.** Two logical qubits go into a single excitation over 4 physical qubits. The circuit is a
  relative-phase Toffoli plus 5 CNOTs, and the decoder is its exact inverse. Routed on a line, it uses **12 CZ (or ECR)
  each way** (`compiled_one_hot`). Generic unitary synthesis of the same permutation needs 155, so the hand-designed
  circuit matters. A better hand compilation might save a few more gates, but the "gates x0.25" sensitivity run shows it
  would not change the conclusion, because dephasing dominates.
- **Why the gain is small:** the one-hot code turns T1 decay into a flagged erasure but does nothing against pure
  dephasing. Real devices have T2 ≈ T1 (Pittsburgh, Boston) or T2 ≈ 0.5 T1 (Kingston, Fez). If T2 = 2 T1 (pure T1, the
  study-2 setting), the same compiled encoder at 200 us on Pittsburgh gives r = -0.57 against -1.00 with no encoding.
  That is the large gain study 2 predicted. With real T2 it gives -1.22 against -1.43.
- **At small n the encoder gives little.** At n = 4 on Pittsburgh the copies for 70% with and without encoding are equal
  within seed noise up to 100 us, and 18 vs 24 (150 us) and 44 vs 62 (200 us) beyond that. At n = 2 the encoder is
  slightly worse at every storage time.

### 5. Readout-error mitigation (`readout_mitigation.png`)

Copies for 90% accuracy with raw readout, readout twirling (random X before readout, undone classically, which makes the
confusion symmetric), and twirling plus per-query rescaling by `1/(1-2p)^(bits)` (TREX). We tested Pittsburgh and
Brisbane at today's errors, and Pittsburgh at 8x and 16x. All three agree within seed spread everywhere (for example
Pittsburgh n = 10: 8.4 / 8.0 / 8.1; Brisbane n = 10: 17.0 / 17.4 / 16.1). The reason is that the learner compares the
mean of `v_P` with that of `v_R`. Rescaling keeps each query's signal-to-noise ratio, and the bias that asymmetric
readout adds to `v_R` is far too small to flip comparisons. Mitigation would matter for *estimating* `tr(P rho)^2`, but
not for this decision.

## Recommendation for a real IBM run (2 to 4 qubits)

- **Device:** a Heron r3 (ibm_boston or ibm_pittsburgh) if your access includes one, else any Heron. Eagle works but
  with about 2x the rate loss.
- **Main experiment: n = 4, no encoding, 8 qubits on the 4 best couplers.** Each pair needs only its own coupler. This is
  the best small size: the noiseless gap is already 10x at 90% accuracy (Clifford 69 copies vs about 7 for two copies on
  Heron r3), and the circuit is one layer of single-qubit gates plus one CZ per pair. At n = 2 the gap is only 3x and
  is easily blurred by device variation. n = 3 (5x) is a useful middle point if time allows.
- **Add a storage-delay sweep on the B qubits,** e.g. `t_mem` = 0, 50, 100, 150, 200 us. The model predicts that at n = 4
  on Pittsburgh the copies for 70% grow 2.0 → 4.7 → 9.6 → 24 → 62, crossing the Clifford value of 26 near 150 us. This
  is the most direct hardware test of studies 1 to 3, and of whether real T2 behaves like the model.
- **Skip the one-hot encoder on hardware.** The model predicts at most a 1.3 to 1.4x gain at n = 4 with real T2, only
  at long storage times, and it needs 12 qubits at n = 4. If there is spare time, the one test worth running is n = 4 with `t_mem` = 150 to 200 us. There
  the model predicts about 1.3x fewer copies at 70%, which is near the edge of what is detectable.
- **Shots:** for example, 300 random (P, R) tasks x 16 Bell snapshots = 4,800 single-shot circuits per setting, run as
  one parametrised circuit with 4,800 parameter bindings (a Sampler PUB), because the product-state preparation changes
  every shot. On the free plan's about 10 minutes a month, that is a few seconds of QPU time per setting plus overhead.
  Running noisy Clifford shadows on the same chip at n = 4 (about 70 copies x 300 tasks) as a measured baseline is also
  cheap.
- **Readout mitigation: not needed** for the learning result. Keep the raw counts.

## Caveats

- No crosstalk, leakage, drift or correlated errors. Pairs are assumed independent. On real devices, parallel CZs on
  neighbouring couplers interfere somewhat. Choosing well-separated couplers (we have spare ones) reduces this.
- Error per gate (from randomized benchmarking) is turned into depolarizing noise plus relaxation. That matches
  qiskit-aer's convention but not coherent errors.
- Each pair uses one T1, T2 and readout value (the mean of its two qubits) in the per-chip analysis. The uniform-median
  analysis uses one value for the whole chip.
- Calibration snapshots are from Feb 2025 (Fez, Brisbane) and Apr 2026 (Boston, Pittsburgh, Kingston). The live numbers
  on the day of a run will differ. Rerun `experiments/hardware_rates.py` with fresh figures (seconds).
- The single-copy baseline is noiseless, which favours the conventional learner. So the advantages reported here are
  lower bounds within the model.

## Files and how to reproduce

- `src/qmem/hardware.py`: device presets, noise channels, small DM simulator, compiled Bell measurement and one-hot
  encoder, pair channels, the exact `HardwareBellTwoCopy` / `HeteroBellTwoCopy` samplers and per-qubit rates,
  per-coupler devices from real chips.
- `tests/test_hardware.py`: Aer density-matrix checks (6 tests, about 5 s).
- `experiments/extract_calibrations.py` → `results/hardware/calibrations.csv`
- `experiments/hardware_rates.py` → `rates_vs_scale.csv`, `thresholds.csv`, `rates_vs_tmem.csv`, `error_budget.csv`
  (about 15 min, mostly the one-hot bisections)
- `experiments/run_hardware_sweep.py` → `sweep_hardware.csv` (966 accuracy curves; about 40 min on 4 cores, run detached)
- `experiments/real_chip_pairs.py` → `chip_pairs.csv`, `chip_learning.csv` (about 10 min)
- `experiments/analyze_hardware.py` → `copies_needed_hardware.csv`, `copies_needed_chips.csv`, `clifford_fit.txt`,
  and the figures `copies_vs_n_devices.png`, `error_scaling.png`, `memory_and_encoder.png`, `readout_mitigation.png`,
  `real_chips.png`, `error_budget.png`
